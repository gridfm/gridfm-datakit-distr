# State estimation

How to run distribution-system state estimation (DSSE) studies on a power-flow dataset: meters
placed on each stored network state, their readings simulated, reference estimators, and the
scoring of estimates against the stored voltages. The packages are
`gridfm_datakit_distr.measurements` (channels, placement, noise),
`gridfm_datakit_distr.state_estimation` (constraints, observability, estimators, priors),
`gridfm_datakit_distr.views.state_estimation` (what an estimator may see, bundles) and
`gridfm_datakit_distr.evaluation.state_estimation` (metrics). Nothing is written to the dataset.

## 1. What an estimator sees

Measurements are simulated on demand from a converged power-flow dataset of schema 2.4.0 or
later (2.x): the meters read the stored node voltages through exact operators, and noise and
outages are drawn per sample. The power flows are not solved again, so one dataset serves any
number of meter placements and noise draws. None of OpenDSS, CasADi, Julia and PyTorch is
needed (`to_pyg_data` imports PyTorch Geometric when called). An earlier schema is refused
(`ValueError`): it stores no output, phases or connection of a network's own PV systems and
storage units, which a service meter would miss.

Three parties see three different things:

| Party | Receives | From |
|---|---|---|
| Estimator | `StateEstimationSample`: the sample's `key` (an identifier, no feature), `network` (`NetworkMeasurementData`: nodes, buses, conductors, base and nominal voltages, source and grounded nodes, the network state's `y_state`, each PD element's terminals and Yprim, the unit connections and node pairs units draw through), `layout`, `observation` (`z`, `sigma`, `present`, `sensor_online`), `prior_flags`, `reference`, `assumptions` | `StateEstimationDataset.observations()`, `iter_dsse_bundle`, `load_dsse_bundle` |
| Evaluator | `ScenarioMeasurementRecord`: the same plus `v_true` (stored node voltages, V), `s_drawn` (unit powers) and `simulation` (clean readings, noise, outages); `ReferenceSample` built from it | `StateEstimationDataset.reference_records()` |
| Study report | `StudyReport`: digests, versions, split, placement, replicate, reference, assumptions, counts of samples, skips, services, outages and exclusions | `StateEstimationDataset.study_report()`; `public_dict()` drops the seed |

No unit set-point (`p0_pu`, `q0_pu`), ideal source voltage (`e_s_pu`), drawn unit power
(`s_drawn`), voltage target of a control, stored voltage, clean reading, noise draw, outage or
bad-data mask, OPF field or seed reaches an estimator, nor any handle to the dataset. The seed
regenerates every noise draw, so a bundle and `public_dict()` leave it out.

## 2. Assumptions and known limitations

- **The model is exact.** Topology, line parameters, and the taps and capacitor steps of each
  network state are given (`ASSUMPTIONS`: `exact_topology`, `exact_line_parameters`,
  `exact_tap_and_capacitor_state`); each network state carries its own `y_state`. Parameter
  errors, wrong switch states and topology identification are outside the workflow, as are
  asynchronous or time-series metering: each sample is one snapshot.
- **Local, not global.** A solver's observability verdict is local: the reduced Jacobian has full
  rank `n_free_vars` at the point. It does not exclude another solution: magnitudes and powers
  admit several power-flow roots (a two-wire test circuit has a high- and a low-voltage root, each
  locally observable).
- **Weak inter-phase angles.** Without synchronized phasors, magnitudes and powers fix the angles
  of source phases b and c relative to phase a only through mutual coupling and a shared neutral.
  On a noisy four-wire test feeder the condition number is about 1e5 and those angles wander by
  tens of degrees while the phase-to-neutral magnitudes stay accurate. Score magnitudes; read the
  complex errors of such a study with care.
- **Unsupported topologies.** A network without source node, with a section no source feeds (an
  unfed island), or with a zone whose voltage to ground is only a numerical convention (IEEE 123's
  bus 610, IEEE 37's bus 775) is `unsupported` for the solvers of §7. The scorer still evaluates
  estimates of it: phase to phase in such a zone, no neutral error there (§8).
- **Zero magnitudes.** A magnitude read at exactly 0 has no derivative; head current channels
  automatically skip terminal positions whose `Yprim` row is identically zero (such as an
  ungrounded transformer winding's ground pad). If another magnitude channel happens to read 0 at
  the evaluation point, the solvers flag an undefined derivative and return `rank_deficient`.
  Readings are not clipped: a noisy magnitude near 0 can read negative.
- **Measured solver limits on catalog feeders.** Both dense and sparse solvers enforce the same
  scale-aware backward-error constraint gate (`max(max_constraint_residual_a, 64 * eps * |L||Y||V|)`),
  so stiff MV switches (such as IEEE 13's `1e7 S` switch) pass at floating-point round-off while
  genuine current-balance violations fail. On large noisy four-wire LV feeders (`csiro_enwl/n02_f5`,
  1,236 nodes) without synchronized phasors, sparse Gauss-Newton with gain-driven Levenberg-Marquardt
  damping and geodesic acceleration converges reliably at 10 %–100 % service coverage (with priors
  below 100 %); at 0 % service share with population priors only, most snapshots still exhaust
  `max_iter` along weakly observable inter-phase angle directions unless a synchronized head phasor
  is added.

## 3. Channels, units and signs

SI units throughout: V, A, W, var, S. Node voltages are complex, in V. Ground (`GROUND = -1` in
node fields) is at 0 V and may appear only as `node_q`. Each channel reads one component (magnitude,
real or imaginary part) of a complex quantity `x`, times its `sign` (+1, or -1 for a meter wired
the other way round):

| Kinds | `x` | Unit | Location | Sign convention |
|---|---|---|---|---|
| `v_mag`, `v_re`, `v_im` | `V[node_p] - V[node_q]` | V | `node_p`, `node_q` | phase against the bus neutral, else ground |
| `i_mag`, `i_re`, `i_im` | `(Yprim_e @ V_local)[t * n_cond + k]` | A | `element_idx`, `terminal`, `conductor_pos` | into the element at the terminal |
| `p_terminal`, `q_terminal` | `sum_k V_local[t * n_cond + k] * conj(i_e[t * n_cond + k])` over every conductor of terminal `t`, neutral included | W, var | `element_idx`, `terminal` | into the element at the terminal |
| `p_service`, `q_service` | `-(V[p] - V[q]) * conj((Y_state @ V)[p])` | W, var | `node_p`, `node_q` | drawn through the pair: import positive, export negative |
| `p_pseudo`, `q_pseudo` | as `p_service`, `q_service`; `ChannelSpec.is_prior` | W, var | `node_p`, `node_q` | as service |

`(Y_state @ V)[p]` is the current the units inject at `p`, so a service channel reads the net
power of every unit at its pair: loads, PV, storage and generators together, a single-phase
service with PV exporting as a negative `p_service`. `CHANNEL_UNITS` maps each kind to its unit.
Voltages and currents are linear in `V`, powers bilinear; `compile_operators(model, layout)`
assembles the sparse forms once per network state and `CompiledOperators.evaluate(v)` gives
every reading in three sparse products. `measurements.jacobian.sparse_jacobian` gives their
analytic Jacobian in `[Re V; Im V]`.

**Angle reference.** `reference` is one of:

- `source_phase_a`, `source_phase_b`, `source_phase_c` (unsynchronized): angles are known up to
  one rotation. The estimators pin `Im V_ref = 0` at the source node of that phase and keep
  `Re V_ref > 0`; the scorer rotates the truth and the estimate, each on its own, to put that node
  on the positive real axis.
- `synchronized`: the phasor channels (`v_re`, `v_im`, `i_re`, `i_im`) share one absolute time
  reference, nothing is pinned, and the scorer rotates nothing, so a common rotation of the
  estimate is an error. The config needs an enabled synchronized voltage channel, and any meter
  reporting synchronized current phasors must also report synchronized voltage phasors. A
  sample keeps its reference while the `v_re` and `v_im` of at least one voltage pair are present;
  otherwise `noise.phasor_loss_policy` decides: `fail` makes the sample ineligible
  (`phasor_reference_lost`), `fallback_unsynchronized` keeps it with `reference` `unsynchronized`.
  When `ReferenceSample.effective_reference` is set to `"unsynchronized"`, the scorer aligns the
  estimate and truth on the first available source phase (in canonical `a, b, c` order) instead of
  keeping the synchronized frame.

## 4. Placement

**Feeder head.** A head is a terminal of an enabled line, switch or transformer whose phase
conductors all sit on the source's phase nodes (a terminal on some of them only is excluded as
`partial_source_terminal`). `head.selector`:

- `unique`: the one head of the network; with none or several, no head meter and an exclusion
  `no_feeder_head` or `ambiguous_feeder_head`. It never picks among several.
- `explicit`: exactly the `[element name, terminal]` pairs of `head.explicit`; an unknown name or
  terminal is a `ValueError`, never substituted.
- `none`: no head meter.

A head meter (`head_scada`, `pmu` when synchronized) reads each phase against its bus neutral
(else ground), the current of each conductor position of its terminal, and the terminal's total
power.

**Service points.** A phase node `p` is a single-phase service point when it is no source node, an
enabled load sits at it, and every enabled unit at it draws through one branch, the same `(p, q)`,
`q` a neutral or ground. Its units are read as one net meter (`service_meter`) of `multiplicity`
customers, its loads. Every other phase node with units is an `ExclusionRecord`:

| Reason | The node |
|---|---|
| `source_node` | is a source node |
| `unsupported_connection` | has a unit whose branches are not covered |
| `multiphase_device` | has a unit with more than one branch (three-phase, split-phase) |
| `delta_or_phase_to_phase` | has a unit drawing phase to phase |
| `ambiguous_return` | has units returning through different nodes |
| `no_load` | has units but no load |
| `no_phase_node` | (a unit on no phase node at all) |

`enumerate_feeder_heads`, `select_feeder_heads` and `enumerate_service_points` return the
candidates with their exclusions; the layout keeps the exclusions and the study report counts
them by reason.

**Nested choice.** `services.share` meters `round(share * n)` (half up) of the `n` service points
of a variant. Each service gets a priority, the keyed BLAKE2b digest of its id under the seed
stream of (`seed`, network, variant index, `placement_id`); the highest are metered. The priority
ignores the share and every other service, so the meters of a 10 % share are among those of 30 %,
those among 60 %, and so on up to 100 %, on every network, and a variant's meters do not depend on
which other networks a dataset holds. Another `placement_id` draws another placement.

**Noise and outages.** Each draw comes from
`SeedSequence(seed, spawn_key=(n0, n1, k, s, tag(stream), r, h0, h1))`: the network key's two
words, the variant and scenario indices, the stream's tag, `replicate`, and the two words of the
BLAKE2b digest of the sensor id (outage) or channel id (error). The key is the sample's
`SampleKey` (`network_id`, `variant_idx`, `s`, `study_id`, `placement_id`, `replicate`) without
study and placement, never `scenario_id`, so a merge, which renumbers scenarios, changes no
reading. Two studies that differ only in the share, the sigmas or the channels give each common
sensor the same outage and each common channel the same standardized error `eps ~ N(0, 1)`: their
comparison is paired. A channel of an online sensor reads `clean + sigma * eps`. Each sensor is out
with probability `noise.sensor_dropout`, and then all its channels are absent (`present` and
`sensor_online` False, `z` 0, `sigma` kept); a sensor out at one probability is out at every larger
one.

## 5. The study config

A study is a YAML file read by `load_measurement_config`, separate from the generation config.
Unknown keys are refused, types are not coerced (`"1"` is no integer), numbers must be finite and
every sigma positive; a `null` sigma disables that channel. The models are immutable:
`with_updates(**fields)` returns a validated copy, and `dump_measurement_config` writes every
resolved field. `scripts/config/dsse_example.yaml`:

```yaml
study: lv_sparse
seed: 42
placement_id: 0 # which meter placement to draw
replicate: 0 # which noise draw on that placement
reference: source_phase_a # angle reference
head:
  selector: unique # the single head terminal of the network
  voltage_sigma_v: 1.0
  current_sigma_a: 0.5
  p_sigma_w: 200.0
  q_sigma_var: 200.0
services:
  share: 0.30 # fraction of service connections with a meter
  voltage_sigma_v: 1.0
  p_sigma_w: 50.0
  q_sigma_var: 50.0
noise:
  kind: gaussian
  sensor_dropout: 0.05 # probability that a reading is missing
```

The sigmas are synthetic benchmark settings, not field-calibrated instrument specifications.

| Key | Default | Meaning |
|---|---|---|
| `study` | required | study id, `SampleKey.study_id` |
| `seed` | 42 | seed of placement, outages and errors |
| `placement_id` | 0 | which placement is drawn |
| `replicate` | 0 | which noise draw on that placement |
| `reference` | `source_phase_a` | `source_phase_a`, `_b`, `_c` or `synchronized` (§3) |
| `head.selector` | `unique` | `unique`, `explicit` or `none` (§4) |
| `head.explicit` | `[]` | `[[element name, terminal], ...]`, with `explicit` only, each once |
| `head.voltage_sigma_v`, `current_sigma_a`, `p_sigma_w`, `q_sigma_var` | 1.0, 0.5, 200.0, 200.0 | head errors (V, A, W, var); per Re/Im component when synchronized |
| `head.synchronized_phasor` | false | head reads `v_re`, `v_im`, `i_re`, `i_im` instead of `v_mag`, `i_mag` |
| `services.share` | 0.30 | share of service points metered |
| `services.voltage_sigma_v`, `p_sigma_w`, `q_sigma_var` | 1.0, 50.0, 50.0 | service errors (V, W, var) |
| `services.synchronized_phasor` | false | service meters read `v_re`, `v_im` |
| `noise.kind` | `gaussian` | the only kind |
| `noise.sensor_dropout` | 0.0 | probability that a sensor is out |
| `noise.bias_by_sensor` | `{}` | constant bias by sensor or channel id (channel unit) |
| `noise.outlier_rate`, `outlier_scale` | 0.0, 10.0 | gross errors: rate, and size in sigmas |
| `noise.pq_correlation` | 0.0 | correlation of one meter's P and Q errors, in (-1, 1) |
| `noise.phasor_loss_policy` | `fail` | `fail` or `fallback_unsynchronized` (§3) |

A head meter other than `none` and a service share above 0 each need at least one sigma.
`study_digest()` hashes the whole resolved config (for private provenance in `StudyReport`);
`public_study_digest()` omits `seed` (used in estimator-facing bundles and estimate metadata);
`placement_digest()` hashes only what decides where meters go and what they read (study, seed,
`placement_id`, reference, head selection, share, channel kinds), so the noise, the sigma values
and `replicate` leave it unchanged.

The dataset stream (`StateEstimationDataset`, `dsse-export`, `dsse-evaluate`) draws Gaussian
errors and outages only. A study with a bias, an outlier rate or a P/Q correlation is refused when
its first sample is drawn (`ValueError: noise settings not simulated yet`, exit 2), never ignored;
`simulate_corrupted_observations` applies those corruptions (§7.4).

## 6. Walkthrough

### Python

The evaluator side writes the samples of a split as a bundle:

```python
from pathlib import Path

from gridfm_datakit_distr.evaluation import make_splits, write_splits
from gridfm_datakit_distr.measurements.config import load_measurement_config
from gridfm_datakit_distr.views.state_estimation import StateEstimationDataset, export_dsse_bundle

root = Path("data/lv_feeders")  # a power-flow dataset of schema 2.4.0 or later
splits = write_splits(
    make_splits(root, "in_distribution"), root / "splits" / "in_distribution.parquet"
)
config = load_measurement_config("scripts/config/dsse_example.yaml")
test = StateEstimationDataset(root, config, splits, split="test")
bundle = export_dsse_bundle(test, Path("bundles/lv_sparse_test"))  # new or empty directory
print(test.study_report().public_dict())
```

`StateEstimationDataset(root, config, splits=None, *, split=None, batch_size=64,
cache_size=64)` selects the power-flow scenarios of `split` of `splits` (as
[Evaluation](evaluation.md#splits): `make_splits(root)` when only `split` is given), else every
scenario. A scenario without a converged power flow, with a missing or ambiguous angle reference,
or with a lost synchronized reference under `fail`, is ineligible and counted by reason
(`pf_not_converged`, `missing_state`, `missing_voltages`, `ambiguous_reference`,
`phasor_reference_lost`), never dropped silently. `observations()` yields the eligible samples by
scenario id (`shuffle=True, shuffle_seed=...` permutes the order alone), `iter_batches()` lists of
them, and `to_pyg_data(sample)` a PyTorch Geometric `HeteroData` with node types `conductor`
(`x`, `angle_reference`), `pd_element` (`x`, `element_idx`) and `channel` (`kind`, `sign`, `z`,
`sigma`, `present`, `sensor_online`, `is_prior`), edge types `y_state`, `pd_terminal`,
`channel_p`, `channel_q` (`is_ground`) and `channel_element`, plus graph-level `reference` and
`sample_key`. Placement and operators are built once per network state and cached.

A bundle (format version `1.2.0`) holds `bundle_manifest.json` (format version, seedless
`public_study_digest`, `realization_digest`, dataset and split digests, state file digests, the
public study report; written last), `states/<hash>.npz` (including preserved OpenDSS node names
and `unit_connections` so per-service priors and service-point enumeration match the original
model) and `states/<hash>.layout.json` per network state, and `observations.parquet`, streamed in
fixed row groups. Every file is written under a temporary name and renamed into place, and the
same inputs give the same bytes. A non-empty directory is refused (`FileExistsError`).
`iter_dsse_bundle(bundle)` streams samples with bounded memory; `load_dsse_bundle(bundle)` loads
them into a list.

The estimator side needs the bundle alone. The priors are fitted on the training split by the
evaluator or a training pipeline (§7.3):

```python
from gridfm_datakit_distr.measurements.placement import enumerate_service_points
from gridfm_datakit_distr.state_estimation import (
    augment_with_priors,
    fit_service_priors,
    model_from_measurement_data,
    solve_wls_dense,
)
from gridfm_datakit_distr.state_estimation.sparse import solve_wls_sparse
from gridfm_datakit_distr.views.state_estimation import (
    iter_dsse_bundle,
    read_dsse_manifest,
    write_estimates_parquet,
)

priors = fit_service_priors(test.reader, splits)  # the train split's scenarios alone
manifest = read_dsse_manifest(bundle)  # reads no dataset
estimates = []
for sample in iter_dsse_bundle(bundle):
    model = model_from_measurement_data(sample.network, layout=sample.layout)
    services, _ = enumerate_service_points(model)
    aug = augment_with_priors(
        sample.layout, sample.observation, services, priors, network_id=sample.key.network_id
    )
    result = solve_wls_sparse(sample.network, aug.layout, aug.observation)
    # up to 250 nodes, the dense reference takes the same inputs:
    # result = solve_wls_dense(sample.network, aug.layout, aug.observation)
    estimates.append((sample.key, result.status, result.v_est, result.wall_time_s))
write_estimates_parquet(estimates, Path("estimates.parquet"), bundle_manifest=manifest)
```

An estimates file has one row per sample: the key columns, `status`, `wall_time_s` and the node
voltages as lists `node_idx`, `v_re`, `v_im` (V, null unless solved). With `bundle_manifest` its
schema metadata names `public_study_digest`, `dataset_manifest_digest` and `realization_digest`;
`read_estimates_parquet` and `iter_estimates_parquet` check them when passed
`expected_public_study_digest`, `expected_dataset_digest` and `expected_realization_digest`
(refusing missing or mismatched `realization_digest` when expected) and require each node once.

The evaluator scores them, and the nominal flat-voltage baseline:

```python
from gridfm_datakit_distr.evaluation import (
    compare_dsse_reports,
    evaluate_dsse,
    evaluate_flat_baseline,
    iter_reference_samples,
)
from gridfm_datakit_distr.evaluation.state_estimation import EstimateRecord
from gridfm_datakit_distr.views.state_estimation import iter_estimates_parquet

references = list(iter_reference_samples(test))
rows = iter_estimates_parquet(
    "estimates.parquet",
    expected_public_study_digest=config.public_study_digest(),
    expected_dataset_digest=test.dataset_digest,
    expected_realization_digest=test.realization_digest,
)
report = evaluate_dsse(references, (EstimateRecord(*row) for row in rows))
flat = evaluate_flat_baseline(references)
print(report.counts.success_rate, report.pooled.subsets["unmetered_customer"].mag_pu)
print(compare_dsse_reports(report, flat).mag_pu["unmetered_customer"])
```

### Command line

The same steps without Python ([Command-line reference](cli.md#dsse-export)):

```bash
gridfm_datakit_distr splits data/lv_feeders --out data/lv_feeders/splits/in_distribution.parquet
gridfm_datakit_distr dsse-export data/lv_feeders scripts/config/dsse_example.yaml \
    bundles/lv_sparse_test --splits data/lv_feeders/splits/in_distribution.parquet --split test
gridfm_datakit_distr dsse-evaluate data/lv_feeders scripts/config/dsse_example.yaml \
    --flat-baseline --splits data/lv_feeders/splits/in_distribution.parquet --split test
gridfm_datakit_distr dsse-evaluate data/lv_feeders scripts/config/dsse_example.yaml \
    estimates.parquet --splits data/lv_feeders/splits/in_distribution.parquet --split test \
    --out report.json
```

## 7. Reference estimators

### 7.1 Constraints

`Y_state` holds every power-delivery element and leaves out the units and the source impedance, so
`Y V = J`, `J` the currents the units and the source inject. A unit moves current only along its
branches (`p` to `q`, or to ground), a source node takes any current. The left null space of that
incidence is spanned by the indicators of the clusters the units' branches join that hold neither
a source node nor a branch to ground, so each cluster gives an exact equation `Lᵀ Y V = 0`: a
conductor no unit touches has `(Y V)_k = 0`, a phase-to-neutral unit's phase and neutral draw equal
and opposite network currents. Topology decides, never a snapshot's powers. The unknowns are
`x = [Re V; Im V] / v_scale` (node base voltages); an unsynchronized study adds `Im V_ref = 0`.
Every estimate meets these constraints to round-off, whatever the readings.

`state_estimation.observability.diagnose_observability` reports the numerical rank of the
reduced weighted Jacobian `J = diag(1 / sigma) Dh N` over the present channels against
`n_free_vars`, also over the metered channels alone (`rank_physical`; priors can make observable
what the meters alone do not), with the singular values, the condition number, and flags for a
rank that changes with the cutoff (`cutoff_sensitive`) and a near-singular point.

### 7.2 Dense and sparse WLS

Both minimize the whitened residuals `r_i = (h_i(V) - z_i) / sigma_i` of the present channels on
the constrained set, from the projected flat nominal start (or `initial_v`), never from the truth.
Both take a `NetworkMeasurementData`, rebuilt into a model with the same nodes and PD elements and
one anonymous unit per allowed branch (`model_from_measurement_data` returns it), or an
`ElectricalModel`.
Without a phasor channel `-V` reads as `V`: a solution with `Re V_ref < 0` is turned round. With
one present it is refused: `ambiguous_reference` (dense) or `invalid_result` (sparse).

- `solve_wls_dense(network, layout, observation, *, reference=None, whitening=None, config=None,
  y_state=None, initial_v=None)`: the reference. An SVD basis `N` of the constraints' null space,
  `x = x0 + N dy`, SciPy's trust-region `least_squares` on `dy`. `WLSConfig`: `max_dense_nodes`
  250 and `max_memory_mb` 128 (guarded before any dense allocation: `size_limit`),
  `cond_threshold` 1e10, `max_constraint_residual_a` 1e-6 (scaled per cluster against
  `64 * eps * |L||Y||V|` via `constraint_excess`), `loss` `linear`, `huber` or `soft_l1`,
  `f_scale` 1.345. Passing a `WhiteningTransform` minimizes `sum rho(W (h - z))` under the same
  rank, conditioning and constraint gates.
- `state_estimation.sparse.solve_wls_sparse(...)` (experimental submodule, same arguments except
  no `whitening`), `SparseWLSConfig`: Gauss-Newton KKT steps with the sparse constraint rows, in
  augmented-Lagrangian form, Ruiz-equilibrated and factorized by SuperLU, with a rho-only Armijo
  line search once feasible, Nielsen gain-driven Levenberg-Marquardt damping (`damping_init = 1e-6`),
  geodesic acceleration on damped steps reusing the same LU factor, `max_iter = 100`, `ftol = 1e-8`,
  and `loss` `linear` or `huber` (`huber_delta` 1.345, by reweighting). No dense `(n, n)` array
  is formed. Rank is read from the undamped KKT pivot ratio at the final point: below `pivot_tol`
  (1e-12) `rank_deficient`, below `ill_cond_tol` (1e-10) `ill_conditioned`. On a synthetic
  1,203-node four-wire feeder it converged in 6 iterations, about 1 s, with a traced Python peak
  of 15.6 MiB; on CSIRO's `csiro_enwl/n02_f5` (1,236 nodes, four-wire), clean readings converge in
  7 iterations (0.86 s, 14.3 MiB, within 1e-6 pu), and noisy 100 % coverage converges in ~48
  iterations (5.3 s, 14.6 MiB, `1.06e-3 pu` customer MAE, `0.011 V` neutral MAE).

An estimate (`v_est`, read-only) is returned only when the status is `ok`, after every check:
finite point, reference on the positive real axis, constraints held, full rank and no undefined
derivative at the solution, bounded conditioning, convergence. The result also holds the
iterations, objective, weighted residuals, constraint residual, wall time and `failure_reason`.

| Status | Meaning |
|---|---|
| `ok` | an accepted estimate |
| `no_measurements` | no channel present |
| `rank_deficient` | fewer present channels than free variables, rank lost at the solution, or an undefined magnitude derivative |
| `ill_conditioned` | condition number above the threshold or cutoff-sensitive rank (dense), or a pivot ratio too small to decide (sparse) |
| `ambiguous_reference` | no unique source node on the reference phase, lost/unsynchronized reference (`""` or `"unsynchronized"`), reference voltage near 0, or a negative one read by a phasor channel (dense) |
| `unsupported` | topology outside the constraints (§2) |
| `size_limit` | the dense build's node or memory guard (dense only) |
| `not_converged` | iteration or evaluation budget spent |
| `invalid_result` | non-finite point, reference off the real axis or negative (sparse with a phasor channel), constraints missed |
| `missing` | no estimate for the sample (evaluation only) |

### 7.3 Pseudo-measurement priors

`fit_service_priors(reader, splits, *, train_split="train", p_std_floor_w=500.0,
q_std_floor_var=250.0, fallback_policy="population", batch_size=64)` reads the converged
scenarios of the training split alone and, per `(network_id, service_id)`, the mean and sample
standard deviation (`ddof=1`, Welford) of the net P and Q each service point draws, read by the
service meter's own operator. A standard deviation is never below its floor; a single observation
gets the floor. A service never seen in training gets the pooled prior of every training
observation (`population`, `is_fallback`) or none (`unavailable`), never a zero. The provenance
records the split, a SHA-256 of the sorted scenario keys fitted, the counts, floors and policy, so
nothing of a validation or test scenario changes the priors. `PseudoMeasurementModel` round-trips
through `to_dict` / `from_dict` and has a `digest()`; `fit_service_priors_from_samples` fits
in-memory samples.

`augment_with_priors(layout, observation, services, priors, *, network_id,
unmetered_only=True)` appends a `pseudo` sensor `pseudo:{service_id}` per service with a prior:
`p_pseudo` and `q_pseudo` channels reading the prior's mean with its standard deviation as sigma,
after every existing channel. With `unmetered_only`, a component is added only when no present
`p_service` / `q_service` channel reads that pair, so a dropped-out meter gets a prior and a live
one none. `n_added_services`, `n_fallback_services` and `unavailable_service_ids` count the result. Because
bundle format `1.2.0` preserves OpenDSS node names and `unit_connections` in
`NetworkMeasurementData`, per-service priors fitted on the dataset and service-point enumeration
match the original model.

### 7.4 Corruptions and robust estimation

`measurements.corruptions.simulate_corrupted_observations(layout, clean_values, config, *, key,
sigmas=None, extra_blocks=())` layers deterministic stress tests on the same seed tree:

1. correlated errors: on a `CovarianceBlock` with `C = L Lᵀ` the error is `L @ eps`;
   `noise.pq_correlation` builds a 2 x 2 block per meter location reading both P and Q
   (`build_pq_covariance_blocks`), `extra_blocks` add others;
2. fixed bias, by channel id and by sensor id (`noise.bias_by_sensor`);
3. gross errors: a channel is an outlier with probability `outlier_rate` (nested in the rate),
   offset by `± outlier_scale * sigma`;
4. outages and the synchronized reference, as in §4.

With none of them the observations are bit for bit those of the plain simulation. The corruptions
stay in `CorruptionMetadata` (`bad_data_mask`: present channels with a gross error or a nonzero
bias); no reading is deleted. The returned `WhiteningTransform` holds `W` with
`W C_present Wᵀ = I`: per block, the inverse Cholesky factor of the covariance of its present
channels, so a reading whose partner dropped out keeps exactly `1 / sigma`.

Robust and correlated dense estimation use `solve_wls_dense(network, layout, observation, *,
reference=None, whitening=whitening, config=WLSConfig(loss="huber"))` (or `loss="soft_l1"` /
`"linear"`), fitting `sum rho(W (h - z))` on the dense constrained set with `f_scale = 1.345` so
a gross error pulls with a bounded force. Every reading stays in the fit; `result.weighted_residuals`
gives the whitened residuals over `observation.present` (spread into a full-length channel array
for detection), and only `ok` estimates are returned.

Bad data is detected, never removed: `state_estimation.robust.flag_bad_data(channel_residuals,
present, threshold=...)` flags the present channels above a threshold, which
`state_estimation.robust.calibrate_bad_data_threshold` chooses on validation samples alone against
their `bad_data_mask`: the largest F1 (`criterion="f1"`) or the smallest threshold within
`target_fpr` false positives (`criterion="fpr"`). Pass the flags as
`EstimateRecord.flagged_bad_data` and the mask as `ReferenceSample.bad_data_mask` to score them
(§8).

### 7.5 Support

Measured on the catalog's default models (`enumerate_feeder_heads`, `enumerate_service_points`,
the constraints' topology check):

| Network class | Examples | Solvers | Head (`unique`) | Service points |
|---|---|---|---|---|
| Four-wire, explicit neutral | `csiro_enwl/n01_f1` (3,628 nodes, 907 neutral) | supported; sparse (dense above 250 nodes: `size_limit`) | one | 55, no exclusion |
| Three-wire (Kron, no neutral conductor) | `ieee_eulv` (2,721 nodes); CSIRO `kron` representation | supported; sparse | one | `ieee_eulv`: 55 |
| Regulated (tap-changing) | `ieee13`, `ieee34` | supported; each network state its own `y_state` | one | 12 and 20; delta and three-phase loads excluded |
| Conventional floating zone | `ieee123` (bus 610), `ieee37` (bus 775; its capacitive zone behind the substation alone is accepted) | `unsupported`; scored by the evaluator | one | 82; `ieee37` 0 (52 delta loads) |
| Several heads at the source | `edp/industrial`, `edp/rural`, `edp/urban` (3, 68, 69 heads) | supported; sparse | none: `ambiguous_feeder_head`; use `explicit` | 0, 1,712, 1,499; many with multiplicity above 1 |
| Split-phase services | `ieee8500` | supported; sparse | none: `no_feeder_head` | 0 (2,354 `multiphase_device`) |
| Schema before 2.4.0 | any | refused (`ValueError`, exit 2) | | |

## 8. Evaluation

`evaluate_dsse(references, estimates, *, expected_study_id=None, strict_keys=False)` scores one
study. It refuses a repeated key, keys of several studies (or not of `expected_study_id`) and an
estimate without reference; an eligible sample without estimate is `missing` (a `ValueError` with
`strict_keys`). An `ok` estimate of the wrong shape or not finite is `invalid_result`, one whose
reference node sits at about 0 V `ambiguous_reference`. Only `ok` samples are scored: a failure
never counts as a zero error. `StatusCounts` groups the eligible samples:
`n_ok + n_unobservable` (`rank_deficient`, `ill_conditioned`) `+ n_unsupported + n_failed`
(`not_converged`, `invalid_result`, `ambiguous_reference`, `no_measurements`, `size_limit`)
`+ n_missing = n_eligible`; `success_rate = n_ok / n_eligible`.

The quantities are those of the [power-flow metrics](evaluation.md#power-flow-metrics), after the
alignment of §3:

- **Pair voltage errors** per unit of each pair's nominal voltage, magnitude
  `||U_est| - |U_true|| / V_nom` and complex `|U_est - U_true| / V_nom`, each phase to its bus
  neutral (to ground without one; phase to phase in a conventional zone), per subset. A customer
  pair's phase node is a node of an enabled load; it has a direct voltage measurement when a
  `v_mag`, `v_re` or `v_im` channel reads that pair. A meter of P and Q only is no voltage
  measurement.

  | Subset | Pairs |
  |---|---|
  | `unmetered_customer` | primary endpoint: customer pairs without a present direct voltage reading |
  | `outage_only_customer` | of those, the pairs whose voltage channel is installed but absent |
  | `never_metered_customer` | of those, the pairs without a voltage channel |
  | `instrumented_customer` | customer pairs with a present direct voltage reading |
  | `all_customer`, `all_pairs` | every customer pair, every pair |

- **Neutral error** in V, `||V_n,est| - |V_n,true||` and `|V_n,est - V_n,true|`, on the neutral
  nodes outside conventional zones.
- **VUF error** `|VUF_est - VUF_true|` of every bus with phases a, b and c.
- **Violation detection** (`voltage`, `thermal`, `neutral`, `any`) at the estimated against the
  true voltages, at the references' `vmin_pu`, `vmax_pu`: `tp`, `fp`, `fn`, `tn`, precision,
  recall and F1.
- **Bad-data detection**, the flagged against the corrupted present channels, when both are given.

Each summary has `count`, `mae`, `rmse`, `p99`, `max` and `n_nonfinite`. `DSSEEvaluationReport`
holds the
`counts`, the errors `pooled` over every `ok` sample, `by_network` (counts and errors per feeder),
the unweighted means over networks `macro_unmetered_mag_mae_pu` and
`macro_all_customer_mag_mae_pu`, the estimator's wall time (`wall_time_mean_s`, `wall_time_p99_s`,
`wall_time_total_s`) and every sample's own metrics; `to_dict()` gives JSON with NaN as null.
`compare_dsse_reports(a, b)` pairs two reports of one study: each one's success rate, and per
subset the magnitude MAE of both on the samples `ok` in both where the subset holds the identical
customer-pair population (`n_population_mismatch` counts common `ok` samples skipped because
different voltage meters were present), with how many samples each wins.
`nominal_flat_voltage(model, reference)` is the zero-measurement baseline: every phase at its
nominal voltage and angle, neutrals at 0 V, transformer phase shifts ignored.

For repeatable multi-coverage and robustness sweeps across splits, see the research scripts
`scripts/benchmarks/dsse_study.py` (`run_coverage_study`, `CoverageStudyConfig`, collapsing
identical placements at 0 % and 100 % and reporting `success_restored_fraction` and
`success_lost_fraction` with and without priors) and `scripts/benchmarks/dsse_robustness.py`
(`run_robustness_study`, paired one-factor-at-a-time dropout, bias, outlier WLS vs. Huber with
validation-calibrated detection, and synchronized phasor arms).
