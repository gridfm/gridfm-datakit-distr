# Evaluation

How to split a dataset for a benchmark and score predictions against its labels:
`gridfm_datakit_distr.evaluation`. The splits, the power-flow metrics and the OPF metrics of
`evaluate_opf_scenario` read the stored tables and import neither OpenDSS nor CasADi;
`evaluate_opf_dispatch` solves the OPF's power flow in OpenDSS. Baseline models are out of scope
for this repository: it provides the protocol, not the models.

## Splits

A split assigns each scenario to `train`, `val` or `test`. Scenarios are identified by the stable
key `(network_id, variant_idx, s)`: the network's catalog id, the variant's index and the
scenario's index within the variant. `scenario_id` is not used as a key, because it encodes the
network's position in the dataset and can change when datasets are merged.

The split of a scenario is decided by a hash of its key, or of the part of the key the regime
keeps together, salted with the regime's name: SHA-256 of the compact JSON array
`[regime, *key]` (UTF-8, `json.dumps(..., ensure_ascii=False, separators=(",", ":"))`), the
first 53 bits of the digest divided by 2^53, a number in [0, 1) that the fractions cut. The
split therefore does not depend on row order, on the number of networks or scenarios, or on a
random generator. Adding networks, variants or scenarios to a dataset, or merging two datasets
generated with the same configuration, leaves the split of every existing scenario unchanged;
with `grouped`, only in `held_out_feeders` ([Network groups](#network-groups)).

| Regime | Test set | Kept together |
|---|---|---|
| `in_distribution` | `fractions` of the scenarios (default 0.70 / 0.15 / 0.15) | nothing: each scenario on its own |
| `held_out_variants` | `fractions` of the variants | the scenarios of a variant |
| `held_out_feeders` | `fractions` of the networks | the variants and scenarios of a network |
| `held_out_source` | every network whose catalog `source` is `test_source` (`csiro_enwl`, `edp`, `epri_ieee`) | train/val: networks (`val_by="network"`) or variants (`val_by="variant"`) |
| `wiring` | every network whose `neutral_representation` is `test_wiring`: `explicit` (four-wire) or `kron` (three-wire) | as `held_out_source` |
| `der_bin` | every variant whose share of customers with PV (`scenario_meta.der_penetration`) is in `[test_der_min, test_der_max]` (default [0.5, 1.0]) | train/val: variants |

In the last three regimes, `val_fraction` (default 0.15 / 0.85, the default fractions' ratio)
splits the scenarios outside the test set into train and val. Networks with a `mixed` neutral
representation are never the test set of `wiring`.

A split whose train or test part comes out empty is refused (`ValueError` naming the regime and the
counts; the command exits with 2). A held-out regime needs networks or variants on both sides of its
cut: IEEE 13 alone has no network to hold out under `held_out_feeders`, and `held_out_variants`
hashes both variants of a 2-variant IEEE 13 dataset into train (the `ieee13_small` example therefore
has 8). `allow_empty=True` returns such a split: that of a part of a dataset, such as one network's
dataset before a merge (each scenario has the split it gets in the merged dataset, unless a grouped
`held_out_source` or `wiring` leaves it out there), or `fractions=(0, 0, 1)`, every scenario in
test, to score a model trained elsewhere. An empty val is allowed: check `split_counts`.

`grouped=True` keeps related networks together ([Network groups](#network-groups)), and
[What a regime measures](#what-a-regime-measures) says in what a test scenario is unseen.

`task="pf"` (the default) keeps the scenarios with a converged power flow, `task="opf"` those
with an OPF label (`opf/opf_meta.opf_status` `Solve_Succeeded` or `fixed_feasible`, and
`verified`: an unverified dispatch is no label; class C included, [OPF labels](opf.md#class-c)),
and `only_labelled=False` keeps every scenario. With `task="opf"`, `require_controls_hold=True`
also leaves out the scenarios whose `opf_meta.controls_hold` is False (the controls would move the
taps or steps at the label's dispatch) and keeps those without controls (null). The filters remove
scenarios but never move one to another split, so the OPF splits are the PF splits restricted to
the OPF labels.

```python
from pathlib import Path

import pyarrow.compute as pc

from gridfm_datakit_distr.evaluation import make_splits, read_splits, split_counts, write_splits

root = Path("data/ieee13_small")
splits = make_splits(root, "held_out_variants")
print(split_counts(splits))  # {'train': 30, 'val': 5, 'test': 5}: 6, 1 and 1 variants
path = write_splits(splits, root / "splits" / "held_out_variants.parquet")

splits = read_splits(path)
test = splits.filter(pc.equal(splits["split"], "test"))["scenario_id"].to_pylist()
opf_splits = make_splits(root, "der_bin", task="opf")  # needs a dataset with OPF labels
```

A split table has one row per scenario, sorted by key:

| Column | Type | Description |
|---|---|---|
| `network_id` | string | catalog id of the network |
| `variant_idx` | int32 | index of the variant |
| `s` | int32 | index of the scenario within the variant |
| `scenario_id` | int64 | the scenario's id in this dataset, for `DatasetReader.scenarios` |
| `split` | string | `train`, `val` or `test` |

`write_splits` and `read_splits` check this schema, and that no scenario is in two splits.

A table holds the `scenario_id` of the dataset it was made on. `FactorGraphDataset` and
`evaluate_predictions` refuse it (`ValueError`) unless every row, of the split asked for or not,
names one scenario of their dataset by its key and by its `scenario_id`; a table with fewer
scenarios than the dataset is fine. They compare the rows and cannot tell where a table was made:
that of a [`merge`](cli.md#merge) input whose networks kept their index is accepted on the merged
dataset, and selects that input's scenarios alone.

`merge` writes the merged dataset only: the split tables and the predictions saved for its inputs
keep the old `scenario_id`. Make the splits again on the merged dataset (with the same regime and
options, each scenario gets the split it had, unless a grouped `held_out_source` or `wiring` now
leaves it out), and the predictions too: they have no key to check, only `scenario_id`.

The command line makes the same tables: `gridfm_datakit_distr splits DATASET --regime REGIME`
prints the counts, and `--out FILE` also writes the table ([Command-line reference](cli.md#splits)).

### Network groups

Some catalog networks are not independent. The feeders of one CSIRO network (`csiro_enwl/n01_f1`,
`n01_f2`, ...) are parts of one ENWL network, and the IEEE European LV test feeder `ieee_eulv` is
ENWL's feeder `csiro_enwl/n01_f1` (buses and line lengths: 905 of its 905 lines are lines of
`n01_f1` by directed bus pair and length) with the IEEE test feeder's own line codes. The catalog
declares them as groups (`group` in `catalog.yaml`): each CSIRO network with all its feeders,
`ieee_eulv` in the group of `csiro_enwl/n01`. Any other network, a custom one included, is alone in
its group, named by its id. A comparison of every pair of catalog networks (by directed bus pair and
length; by length, resistance and reactance of each line, names ignored; by the lengths of each line
and of its neighbours) found no other pair sharing more than half of either's lines. Copies outside
the catalog, such as a custom network built from a catalog one, are not detected.

`grouped=True` (`--grouped`) keeps groups together instead of networks in `held_out_feeders`,
`held_out_source` and `wiring`; other regimes refuse it:

- `held_out_feeders` hashes `[regime, group]` instead of `[regime, network_id]`, so each group is
  in one split;
- `held_out_source` and `wiring` keep their test set. A network outside it that shares a group
  with a network in it is left out of the table, and `make_splits` issues a `UserWarning` that
  names it and counts its scenarios (the command prints it as a `note:` line). The train/val cut
  by `network` hashes the group. A network added to the test set, by a new network or a merge,
  therefore leaves out the networks of its group that had a split before.

A network to which the catalog gives no group gets the split it has without `grouped`. The groups
are those of the installed package's catalog, not a column of the dataset, so a dataset made by an
earlier version splits the same way. Save the split Parquet with `write_splits` and record the
installed catalog and package version alongside it. Rebuild the splits after a merge, since a
merge can change the `scenario_id` values a saved split refers to. The group assignments do not
change.

### Temporal splits (QSTS datasets)

The outputs of one trajectory, and of trajectories that read overlapping rows of the same source
series, are correlated: a key-local hash would put neighbours of a test output into training.
Calling `make_splits(qsts_root, "in_distribution")` therefore issues a `UserWarning`, and passing
`split=...` without an explicit `splits=` table to `FactorGraphDataset`, `evaluate_predictions` or
`io.sequences.dataset_windows` is refused (`ValueError`) on QSTS datasets.

The temporal splits of a QSTS dataset are separate regimes, available from both Python
(`gridfm_datakit_distr.evaluation.make_temporal_splits`) and the CLI
(`gridfm_datakit_distr splits DATASET --regime temporal` or `temporal_held_out_feeders`); the six
snapshot regimes above are unchanged. They return the split table (the same schema, read by
`select_scenarios` and the views) and a report:

- **Series.** A trajectory starting at source row `a` covers rows `[a, a + W + M·T)` (`M` input
  rows per output), warm-up included, of its network's series; every variant of a network reads the same series, and so do
  the networks of one catalog [group](#network-groups).
- **Overlap groups.** Trajectories of one series whose intervals overlap, transitively, form one
  group. Groups are formed on every trajectory, failed ones included, before outputs without a
  label are dropped, so a failure never changes what is kept together.
- **`temporal`.** Two cutoffs `t1 <= t2` in seconds of the series (`cutoffs_s`; by default the
  `fractions` of the span of all trajectories): a group ending by `t1` is train, one within
  `[t1, t2]` val, one starting at `t2` or later test. A group crossing a cutoff is left out whole;
  the report counts its trajectories and outputs.
- **`temporal_held_out_feeders`.** The trajectories of `test_networks` are the test set. The other
  trajectories are train before `t1` and val after it, and any of them in a group with a test
  trajectory (a sibling network reading the same rows) is left out and named in the report.

One connected group can make a requested split impossible; an empty train or test part is refused
unless `allow_empty=True`.

### What a regime measures

| Regime | Unseen in test | Not measured |
|---|---|---|
| `in_distribution` | scenarios (operating points) of known variants | transfer: every variant of every network is in train |
| `held_out_variants` | variants (line lengths, earthing, phases, PV) of known networks | an unseen network: its other variants are in train |
| `held_out_feeders` | feeders: no variant of a test network is in train | an unseen network: a test CSIRO feeder can have sibling feeders in train, and `ieee_eulv` and `csiro_enwl/n01_f1` can be on opposite sides (over the whole catalog, 15 of the 16 test networks are CSIRO feeders with a sibling in train, the 16th IEEE 37). With `grouped`: an unseen network group |
| `held_out_source` | a source: no network of `test_source` is in train | a clean source transfer without `grouped`: with `test_source="epri_ieee"`, `ieee_eulv` is tested while `csiro_enwl/n01_f1`, the same feeder, and its siblings are in train or val; with `"csiro_enwl"`, the other way round. With `grouped`: they are left out of train and val |
| `wiring` | a neutral representation | as `held_out_source`: `ieee_eulv` (three-wire) and `n01_f1` (four-wire) fall on opposite sides without `grouped` |
| `der_bin` | a range of PV shares | an unseen network: each network has variants on both sides |

### Counts per source and split

`split_counts` gives the scenarios per split. The power-flow and OPF statuses are in
`scenarios/scenario_meta.pf_status` and `opf/opf_meta` (`opf_status`, `verified`), and the source
in `catalog/networks`; `gridfm_datakit_distr.stats.compute.summary(root)` counts them per
network over the whole dataset. Per source and per split, join them with a split table of every scenario
(`only_labelled=False`: each `scenario_meta` row is an attempted power flow):

```python
import pyarrow.compute as pc
import pyarrow.parquet as pq

from gridfm_datakit_distr.evaluation import make_splits
from gridfm_datakit_distr.opf.support import opf_label_mask

splits = make_splits(root, "held_out_source", test_source="edp", only_labelled=False)
catalog = pq.read_table(root / "catalog" / "networks.parquet", columns=["network_id", "source"])
meta = pq.read_table(root / "scenarios" / "scenario_meta", columns=["scenario_id", "pf_status"])
opf = pq.read_table(root / "opf" / "opf_meta", columns=["scenario_id", "opf_status", "verified"])
opf = opf.append_column("opf_label", opf_label_mask(opf))  # verified OPF label
t = splits.join(catalog, "network_id").join(meta, "scenario_id").join(opf, "scenario_id")
t = t.append_column("pf_converged", pc.equal(t["pf_status"], "converged"))
fixed = pc.and_(t["opf_label"], pc.equal(t["opf_status"], "fixed_feasible"))
t = t.append_column("fixed_feasible", fixed)
columns = ["scenario_id", "pf_converged", "opf_label", "fixed_feasible"]
counts = t.group_by(["source", "split"]).aggregate(
    [(c, "count" if c == "scenario_id" else "sum") for c in columns]
)
for row in counts.sort_by([("source", "ascending"), ("split", "ascending")]).to_pylist():
    print(row)  # scenario_id_count: attempted, pf_converged_sum, opf_label_sum, fixed_feasible_sum
```

A dataset without OPF labels has no `opf/opf_meta`: leave out the three OPF lines and columns.

## Power-flow metrics

`evaluate_pf_scenario` compares predicted node voltages (complex, V, in the order of the
variant's nodes) with a scenario's label; `aggregate_pf` pools the scenarios. The quantities are
those of the dataset statistics (`stats/stats.json`):

- **Phase-to-neutral voltage error**, per unit of each pair's nominal voltage: the magnitude
  error `||V_pred| - |V_true|| / V_nom` and the complex error `|V_pred - V_true| / V_nom` of
  `V_p - V_n`, each phase node to its bus's neutral (to ground at a bus without one;
  phase-to-phase in a zone whose voltage to ground is a numerical convention). Reported on every
  pair (`all_*`) and on the customers' pairs (`customer_*`): the pairs whose phase node is a node of
  an enabled load.
- **Per-phase error**: the magnitude error of the pairs of phases `a`, `b` and `c` (`phase_vm_pu`).
- **Neutral voltage error**: `||V_n_pred| - |V_n_true||` and `|V_n_pred - V_n_true|` of every
  neutral node to ground, per unit of its nominal line-to-neutral voltage. A three-wire network has
  no neutral node: the summary then has `count` 0 and NaN values.
- **VUF error**: `|VUF_pred - VUF_true|` of every bus with phases a, b and c, with
  `VUF = |V2| / |V1|` (dimensionless).
- **Violation detection**: per scenario, whether the predicted and the true voltages show a
  violation; `TP`, `FP`, `FN`, `TN`, precision, recall and F1 over the scenarios. `voltage`: a pair
  the OPF bounds outside `[vmin_pu, vmax_pu]` of its nominal voltage (pass
  `networks.voltage_limits`): the pairs of the voltage errors above, but phase to phase at a bus
  without neutral in any zone without a ground reference (also IEEE 37's, which line capacitance
  ties to ground), and the phase-to-phase branches of delta and split-phase loads and generators
  ([OPF labels](opf.md#the-problem)); `thermal`:
  a rated transformer above its ratings (largest loading, as the dataset's
  `networks.trafo_thermal_mode`: [OPF labels](opf.md#transformer-ratings)) or a phase conductor of a line or
  switch with a declared ampacity above it; `neutral`: a neutral conductor of such a line above its
  ampacity; `any`: one of them. Currents are `Yprim · V`. `thermal` and `neutral` count only in the
  scenarios of networks where something is rated. A non-finite predicted voltage, or the loading
  it gives, is within no limit: it counts as a predicted violation. Precision, recall and F1 are
  NaN without the positives they divide by.

Each summary has `count`, `mae`, `rmse`, `p99` (the smallest error with 99 % of the errors at or
below it) and `max` of the absolute errors, pooled over every pair, node or bus of every scenario.

The variant's model (`VariantData.model`) has no Yprim for tap-dependent elements (regulated
transformers): their currents and the grounding they provide depend on the network state. For
such a variant pass the model at the scenario's state, `DatasetReader.state_model`;
`evaluate_pf_scenario` raises `ValueError` if a Yprim is missing.

```python
import json

from gridfm_datakit_distr.evaluation import aggregate_pf, evaluate_pf_scenario
from gridfm_datakit_distr.io.reader import DatasetReader

reader = DatasetReader(root)
evaluations = []
for sc in reader.scenarios(test):
    v_pred = predict(sc)  # your model: complex node voltages (V), the variant's node order
    model = reader.state_model(sc)  # with the Yprims of the scenario's network state
    evaluations.append(evaluate_pf_scenario(sc, v_pred, 0.94, 1.10, model_at_state=model))
print(json.dumps(aggregate_pf(evaluations).to_dict(), indent=1))
```

## OPF metrics

A predicted dispatch (`OPFDispatch`: active and reactive power of each PV unit, wind unit,
storage unit and dispatchable generator, W and var; a storage unit's active power is its
set-point; a custom network's own units are no part of it and stay at their stored output) is
checked by a power flow: in OpenDSS, as the labels are
([OPF labels](opf.md)), or on the stored tables. `evaluate_opf_dispatch` sets the dispatch on an engine context that holds
the scenario (loads and source voltage set, controls frozen, the label
tolerance), solves with the controls off, measures the solution, and gives the generators back
their outputs. `OPFScenarioSpec` holds what the scenario's OPF needs, all of it stored in the
dataset: the units' names, available power, rating and reactive limit (`scenarios/der`,
`opf/opf_der.q_max_var`; a generator's available capacity `a · P^max` is the bound of its `p`, and
`dg.inverter_kva_per_kw` times it the radius of its capability circle; a storage unit's set-point
and inverter rating), the costs (`opf/opf_meta.source_c1`, `source_c2`, `source_c1_export`,
`source_c2_export`, `opf/opf_der.c1`, `c2`, and
the reactive tie-break `cq` from the manifest's `opf.costs.q_tiebreak_pu` and
`scenarios/der.s_rated_va`), the objective's settings (`opf.zip_objective`, with the loads'
set-points of `scenarios/loads` for `loss_aware`, and `opf.source_power_at`), the source voltage
(`scenario_meta`), the voltage bounds, and the label's objective and dispatch
(`opf/opf_meta.objective`, `opf/opf_der.p_w`, `q_var`), and the dataset's
`networks.trafo_thermal_mode`. Its optional `s_base_va` is the power
base of the label's NLP: the power of ten at or below a tenth of the customers' total nominal
`|S|`, at least 1 kVA (`opf.problem.power_base`, [OPF labels](opf.md)).

`OPFScenarioSpec.from_dataset(reader, scenario_ids)` reads the specs of scenarios with an OPF
label (`Solve_Succeeded` or `fixed_feasible`, and `verified`; `ValueError` for any other, an
unverified one included), with the label's `controls_hold` (None without controls), from a
`DatasetReader`, with the bounds of the manifest's `networks.voltage_limits`; it raises
`ValueError` for a dataset with dispatchable generators made before their capability circle
(no `dg.inverter_kva_per_kw` in its manifest), and reads a manifest without the objective's
settings as `q_tiebreak_pu` 0, `import_cost` and `ideal`, the objective it was labelled with. The
dataset does
not store the NLP's power base: `s_base_va` is None (set it with `dataclasses.replace`). Nor
can it be recovered from the tables: the customers' nominal loads it comes from are not stored
(`scenarios/loads` holds each scenario's drawn powers, `catalog/networks.s_base_va` the
normalisation's base), and a base guessed from the drawn loads can land a power of ten too
high, which would pass outputs on a unit of scale 0 that the label's verification rejects. A
dataset's own labels need none: the OPF fixes a unit whose scale is 0 (a generator out of
service, `p_max = 0`) with equal bounds, which Ipopt takes out of the problem, so its label is
exactly 0 (710 such labels on IEEE 37, all zero), and every PV and wind unit has a positive rating; the
labels evaluate feasible with `s_base_va` None. A predicted dispatch has to put such units at
exactly 0 too (their `scenarios/der.p_avail_w` is 0). The engine context must hold the scenario
as stored, its source voltage included (`scenario_meta.source_v_pu`, float32): at the
unrounded value a stiff source delivers about 1 W more or less (up to 50 W behind IEEE 37's
230 kV source), and the objective moves with it.

`DatasetReader.opf_scenarios(ids)` reads the labels themselves, one `OPFData` per scenario of
`ids` in that order, labelled or not: the fields of `opf/opf_meta` (`opf_status`, `opf_class`,
`verified`, `controls_hold`, `objective`, `source_p_w`, `source_c1`, `source_c2`,
`source_c1_export`, `source_c2_export`, `opf_state_id`, `curtailment_w`; the export costs and
the state fall back to `source_c1`, `source_c2` and the scenario's `state_id` in a dataset before
schema 2.3.0), the dispatch of the units as arrays in stored order (the PV units, the wind
units, the storage units, then the generators: `der_element_idx`, `der_p_w`, `der_q_var`, `der_q_max_var`, `der_c1`, `der_c2`) and
the OPF's node voltages `v` (complex, V, in node order). Without a label (unverified included,
also where a dataset of an earlier version stored its dispatch) the arrays are empty and `v` is
None. Like the rest of `io.reader`, it imports neither OpenDSS nor CasADi.

```python
test_opf = opf_splits.filter(pc.equal(opf_splits["split"], "test"))["scenario_id"].to_pylist()
labels = {o.scenario_id: o for o in reader.opf_scenarios(test_opf)}
v_opf = labels[test_opf[0]].v  # the OPF's node voltages, as ScenarioData.v holds the power flow's
```

`evaluate_opf_scenario` scores a dispatch without OpenDSS. It sets the dispatch on a stored
scenario (`DatasetReader.scenarios(ids, opf_state=True)`, at the OPF's network state
`opf_meta.opf_state_id`, a class-C scenario's included; loads and storage as stored), solves the
power flow on the admittance of that network state with the stored source, as the closed loop does
(`validate.closed_loop.fixed_point`), and measures the solution as `evaluate_opf_dispatch` does.
The fixed point holds every generator and constant-power load at its power and a ZIP load at its
ZIP power at the voltages reached, so `setpoints_ok` is true whenever it converges: OpenDSS's
switch to constant impedance outside [`vminpu`, `vmaxpu`] has no counterpart here. On the test networks the two agree within 1e-6 pu on the excesses and 1e-5 of the
objective. As for the power-flow metrics, pass the model at the scenario's network state
(`model_at_state`) for a variant with regulated transformers.

```python
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, aggregate_opf, evaluate_opf_scenario

specs = OPFScenarioSpec.from_dataset(reader, test_opf)
evaluations = []
for sc in reader.scenarios(test_opf, opf_state=True):
    spec = specs[sc.scenario_id]
    predicted = predict_dispatch(sc, spec)  # your model: an OPFDispatch, in the spec's unit order
    model = reader.state_model(sc)
    evaluations.append(evaluate_opf_scenario(sc, spec, predicted, model_at_state=model))
print(json.dumps(aggregate_opf(evaluations).to_dict(), indent=1))
```

Per scenario (`OPFScenarioEvaluation`):

- `converged`, `setpoints_ok` (every load and generator at its set-point) and `feasible`
  (converged, set-points met and every excess below `tol_pu`, default 1e-6);
- the size of each violation, an excess per unit, 0 within the bound: voltage
  (`|V_p - V_n|` beyond its bounds, per unit of the pair's nominal voltage, over the pairs the
  OPF bounds; with the dataset's `v_nev_max_v`, also each capped neutral's `|V_n|` above the cap,
  per unit of the neutral's nominal line-to-neutral voltage: `OPFScenarioSpec.v_nev_max_v`, None for none), transformers
  (largest loading above 1, as `OPFScenarioSpec.trafo_thermal_mode`), lines and switches with a declared ampacity (largest conductor
  current above it, per unit of it), inverters (`|p + jq|` above the rating of a PV or wind unit,
  above the capability circle of a generator, per unit of it), and control bounds
  (`0 ≤ p ≤ p_avail`, `|q| ≤ q_max` of a PV or wind unit per unit of its rating;
  `0 ≤ p ≤ p_max`, `|q| ≤ q_max` of a generator per unit of `p_max`; `p` at its set-point,
  `|q| ≤ q_max` of a storage unit per unit of its inverter rating). A unit rated 0 (or a
  generator out of service) has an infinite excess at any output beyond `tol_pu · s_base_va`,
  the round-off the label's verification accepts, which labels of earlier generators can hold
  (the NLP now bounds such a unit to exactly 0; at any nonzero output when `s_base_va` is not
  given), and a non-finite control an infinite excess. The voltage,
  transformer and line excesses are NaN when the power flow does not converge;
- the objective of the label's OPF, `Σ c2 p² + c1 p` over the source (the active power it
  delivers at the solved voltages, at its terminal or its ideal voltages as the label's
  `opf.source_power_at`; its export at `source_c1_export`, `source_c2_export`) and the controls, plus `Σ cq q²`, minus with `loss_aware` the source's
  `c1` times the ZIP loads' deviation from their set-points at the solved voltages
  ([OPF labels](opf.md#the-problem)), and its signed gap to the label's objective
  (negative when the prediction is cheaper), absolute and relative
  (`gap / max(|objective_label|, 1)`);
- the dispatch error against the label: MAE, RMSE and maximum of `p` (W) and `q` (var), and
  `p_rel_l1 = Σ |Δp| / Σ |p_label|`. It needs no power flow (`dispatch_error`).

`aggregate_opf` gives the convergence and feasibility rates over every scenario, summaries of
the excesses and objective gaps over the scenarios where they are defined, the relative gap over
the feasible scenarios alone (`feasible_objective_gap_rel`: an infeasible dispatch can undercut
the label's objective), and the distribution over scenarios of each dispatch error (NaN when a
prediction is not finite; `p_rel_l1` over the scenarios where it is defined), and
`controls_hold_true`, `controls_hold_false`: the scenarios whose label's controls hold or would
move (`OPFScenarioEvaluation.controls_hold`, the label's, not the prediction's; the others have no
controls). Score OPF predictions on the splits made with `task="opf"`.

The excesses are summarised as the power-flow errors are (`count`, `mae`, `rmse`, `p99`, `max`
of their absolute values). The objective gaps and the dispatch errors are per-scenario values
summarised as a distribution over scenarios, signs kept: `count`, `mean`, `min`, `p05`, `p50`,
`p95`, `p99` (each the smallest value with at least that share of the values at or below it)
and `max`, NaN without values (`ValueSummary`). A negative `objective_gap_abs.min` is a
prediction cheaper than its label, feasible or not.

## QSTS trajectory metrics

`evaluate_qsts(root, predictions, splits=..., split=...)` scores a model's rollout of QSTS
trajectories (`gridfm_datakit_distr.evaluation.qsts`). A `QstsTrajectoryPrediction` names a
trajectory by `(network_id, variant_id, trajectory_id)` and holds one `QstsStepPrediction` per
output `step_idx`:

- `v_complex`: the node voltages (V, SI, the variant's node order), as `evaluate_pf_scenario`
  takes them. `QstsStepPrediction.from_factor_graph(graph, v_pu)` denormalizes a
  `FactorGraph`'s per-unit `(N, 2)` prediction.
- `energy_source_j`, `energy_losses_j` (J, optional): the interval energies of
  `scenarios/scenario_meta`.
- `storage_e_after_j` (J, optional): each storage unit's energy at the step's end, by
  `element_idx`, as in `trajectories/storage`.

The trajectory can also carry `events`: predicted `(engine_time_s, device, reason)` rows, as in
`trajectories/events`. None means events are not scored.

**Selection.** The steps scored are the outputs with a power-flow label of the selected
trajectories. The hygiene is that of the sequence and window views:

- A split table of several splits needs `split` (`ValueError`), so no trajectory mixes splits.
- `split` alone is refused on a QSTS dataset. Make the table with `make_temporal_splits`.
- A snapshot dataset (no `trajectories/paths`) is refused.
- With neither `splits` nor `split`, every predicted trajectory is scored.
- A selected trajectory or step without a prediction is an error, and so is a repeated one.
- A prediction outside the selection is ignored.

**Per trajectory** (`QstsTrajectoryScore`):

| Field | What it measures |
|---|---|
| `pf` | `aggregate_pf` of the trajectory's steps, each scored by `evaluate_pf_scenario` at the model of its network state: customer, per-phase and neutral voltage errors, VUF, violation detection ([Power-flow metrics](#power-flow-metrics)) |
| `violation_duration` | per category (`voltage`, `thermal`, `neutral`, `any`): steps and seconds (`duration_s`) in violation at the true and at the predicted voltages, `error_s = pred_s - true_s`, and the per-step confusion counts |
| `peak` | the largest voltage excess over the OPF's bounds (pu, `voltage_excess_pu`) and the largest transformer or line loading (1 at the rating) over the trajectory, true and predicted |
| `energy` | MAE (J) and `Σ|error| / Σ|true|` of `energy_source_j` and `energy_losses_j`, over the steps with a finite prediction |
| `storage` | MAE and largest error of the energy after each step (J), and as a fraction of the unit's capacity (`e_after_j / soc` of the true row) |
| `events` | confusion counts (tp, fp, fn), precision, recall and F1, and the mean `\|Δt\|` (s) of the matched events, overall and per `reason` |

**Events.** Events are matched per `(device, reason)`. Candidate pairs are those within
`event_tol_s`, which defaults to the trajectory's `output_step_s`. They are taken nearest first,
each event at most once. A matched pair is a true positive, an unmatched prediction a false
positive and an unmatched true event a false negative. Both sides are first restricted to the
scored steps' intervals `(t - duration_s, t]` on the engine clock, where
`t = warmup_steps · input_step_s + elapsed_s`. Warm-up events and events of unscored steps are
therefore never counted. `match_events` is the matcher on its own.

**Rollout drift** (`by_horizon`, `HorizonBinSummary`). The steps are binned by their offset
`h = step_idx` from the trajectory's start on `horizon_edges`, which defaults to
`(1, 4, 12, 24, 96)`: bins `[0, 1)`, `[1, 4)`, …, `[96, ∞)`. Each bin reports its step count, the
customer magnitude MAE and 95th percentile (pu), the neutral magnitude MAE (pu) and the VUF MAE.
An autoregressive model's error growing with `h` is its drift.

**Aggregation** (`QstsEvaluationReport`):

- `overall` is micro: every step pooled.
- `macro_customer_vm_mae_pu` is the unweighted mean of the trajectories' customer MAE.
- `by_network` pools the steps per network.
- The durations, energies, storage errors and events are pooled. The event timing MAE is
  weighted by matches.
- `peak_v_excess_mae_pu` and `peak_loading_mae` are means over trajectories of
  `|pred - true|` of the peaks.

`to_dict()` gives JSON-ready values, with NaN where a value is undefined.

**Reference floor.** `evaluate_qsts_persistence(root, splits=..., split=..., mode=...)` needs no
model and no engine. It predicts each step from the truth of the previous labelled step
(`previous_step`) or of the trajectory's first labelled step (`initial_step`). The interval
energies and the storage energies are persisted in the same way, and no events are predicted.
The first labelled step is the rollout's initial condition, so both modes predict it exactly.
`compare_qsts_reports(candidate, baseline, tie_tol_pu=0.0)` pairs two reports of the same
trajectories. Per trajectory it gives the candidate's customer MAE minus the baseline's, their
distribution, and the wins, ties and losses.

```python
from gridfm_datakit_distr.evaluation import (
    compare_qsts_reports,
    evaluate_qsts,
    evaluate_qsts_persistence,
    make_temporal_splits,
)

splits, _ = make_temporal_splits(root)
model = evaluate_qsts(root, rollouts, splits=splits, split="test")
floor = evaluate_qsts_persistence(root, splits=splits, split="test")
print(compare_qsts_reports(model, floor).to_dict())
```

## Multi-period plan metrics

`evaluate_plan_predictions(root, predictions, splits=..., split=...)` scores predicted dispatches
of the planned windows in `plans/*` (`gridfm_datakit_distr.evaluation.plans`). Its labels are
the windows of `WindowGraphDataset`:

- By default only complete windows with a verified plan (`only_verified`); `run_id` selects one
  run.
- The [split](#splits) hygiene is the view's: a window is kept when every one of its periods is
  in the split.
- With neither `splits` nor `split`, every predicted window is scored. Otherwise a selected window
  without a prediction is an error.

A `PlanPrediction` is keyed by `(run_id, network_id, variant_id, trajectory_id, window_id)` and
holds:

- `p_w`, `q_var`, `(H, U)` (W, var): the injections of the `H` periods and `U` controllable units,
  in `PlannedWindowGraph.unit_device` order (ascending `element_idx`).
- `p_ch_w`, `p_dis_w`, `(H, B)` (W, optional): the coupled storage units' charge and discharge,
  by default `max(-P, 0)` and `max(P, 0)`, so that `P = P_dis - P_ch`.
- `e_j`, `(H + 1, B)` (J, optional): the storage energy, by default rebuilt from the initial
  energy and the net powers.
- `source_p_w`, `(H,)` (W, import positive, optional): the source's active power.

`PlanPrediction.from_window_graph(window, p_pu, q_pu, ...)` denormalizes per-unit predictions by
the window's `s_base_va`.

**Engine-free scores** (`PlanWindowScore`):

| Field | What it measures |
|---|---|
| `dispatch`, `by_kind` | absolute errors of `p` and `q` against `plans/window_actions` (W, var and pu of `s_base_va`: count, MAE, RMSE, p99, max), over every unit and per DER kind (`pv`, `wind`, `bess`, `dg`) |
| `joint_feasible`, `first_failure`, `check_excesses` | the joint checks of `opf.plan.check_plan` on the prediction: storage ratings and capability circle, charge/discharge split, exclusivity and prescribed direction, the rebuilt energy within the usable range, the terminal requirement, DG ramps. Each check reports its largest excess per unit of its scale; a check passes at most `TOLERANCE_PU` |
| `energy` | MAE and largest error of the predicted (or rebuilt) energy against `plans/window_energy.e_planned_j`, in J and as a fraction of the usable range |
| `source_p_mae_w` | the predicted source power against `plans/window_steps.source_p_w` |
| `predicted_cost_eur`, `cost_gap_eur`, `cost_gap_rel` | the money of the prediction at the declared tariff (`opf.temporal.monetary_costs`, terminal value included) against `plans/windows.cost_eur`. The gap is signed (negative when cheaper) and relative to `max(\|label\|, 1 EUR)`. NaN without a predicted source power |
| `label_replay_status` | the label window's live replay status, as context |

The joint checks run on the prediction under the window's declared rules, rebuilt from the
stored tables and the manifest:

- **Storage limits.** The charge and discharge ratings are `-p_min_w` and `p_max_w` of the
  storage actions, and the reactive limit and inverter rating are theirs too. The usable range is
  `[e_lo_j, e_hi_j]` of boundary 0, the capacity `e_hi_j / scenarios.storage.soc_max`, and the
  efficiencies are those of `scenarios.storage`.
- **Terminal requirement.** `[e_lo_j, e_hi_j]` of boundary `H`.
- **Tariff and rule.** The tariff, terminal rule and prescribed directions of `scenarios.plans`.
- **Checks that hold by construction.** The prediction is set at the prescribed states and
  durations, and its money is computed here, so the `state`, `duration` and `price` checks always
  pass.
- **Undeclared runs.** A run the manifest does not declare has no efficiencies, and is refused.

**In OpenDSS.** `evaluate_plan_opendss(root, predictions, hold_of, ...)` adds the AC power flow of
every period. `hold_of(key)` returns the window's `Hold` (`opf.plan_verify`): for each period
`k`, a context manager giving an engine context that holds the period's scenario at its
prescribed state, controls off.

Each period is measured as `evaluate_opf_dispatch` measures a snapshot dispatch: voltage,
transformer, line, inverter and control-bound excesses. The measurement is against the period
output's `OPFScenarioSpec.from_dataset`, with each storage unit's set-point the predicted power
and its reactive limit the window's. Every period's output therefore needs a verified OPF label.
The money is recomputed at the solved source power.

A window reports `stage_feasible` when every period is feasible, and `full_feasible` when the
joint checks pass as well. The engine is imported inside the function alone, so importing
`gridfm_datakit_distr.evaluation` still imports neither OpenDSS nor CasADi.

**Aggregation** (`PlanEvaluationReport`):

- `joint_feasibility_rate`, `stage_feasibility_rate` and `full_feasibility_rate`. The last two
  are NaN without OpenDSS.
- The largest excess of each joint check and, with OpenDSS, of each AC limit over every period
  (`ac_excesses`).
- The dispatch errors pooled over windows, overall and per kind.
- The energy errors.
- The distribution of `cost_gap_rel`: mean, median `p50` and `p95`.
- The counts of the label windows' replay statuses.

**Reference floor.** `evaluate_plans_zero_action_baseline(root, ...)` scores
`zero_action_predictions`, which needs no model:

- PV and wind at their available power within their rating (`p_max_w`)
- DG at `p_min_w`
- storage idle
- every `q` at 0

With `evaluate_plan_opendss` the same predictions get an AC cost. `compare_plan_reports(candidate,
baseline)` pairs two reports of the same windows. It gives the per-window difference of the `p`
MAE (pu), its distribution, wins, ties and losses, and the windows joint-feasible in both reports,
in the candidate alone or in the baseline alone.

```python
from gridfm_datakit_distr.evaluation import (
    PlanPrediction,
    compare_plan_reports,
    evaluate_plan_predictions,
    evaluate_plans_zero_action_baseline,
)
from gridfm_datakit_distr.views.window_graph import WindowGraphDataset

windows = WindowGraphDataset(root, splits=splits, split="test")
preds = [PlanPrediction.from_window_graph(w, *model(w)) for w in windows]
report = evaluate_plan_predictions(root, preds, splits=splits, split="test")
floor = evaluate_plans_zero_action_baseline(root, splits=splits, split="test")
print(report.joint_feasibility_rate, compare_plan_reports(report, floor).to_dict())
```

## Scoring a prediction file

`evaluate_predictions(dataset, predictions, task, splits=..., split=...)` runs the loops above on a
Parquet file of predictions (or a directory of parts) in the layout of the label tables:
`scenarios/node_results` for `pf`, `opf/opf_der` for `opf`. It selects the scenarios of a split
as `FactorGraphDataset` does, with the same checks of the table ([Splits](#splits)), else every
scenario predicted, reads them in batches, scores each at the model of its network state against
the manifest's voltage limits, and returns an `EvaluationResult` (`to_dict()` for JSON). Like the
metrics, it imports neither OpenDSS nor CasADi. The command line runs it:
`gridfm_datakit_distr evaluate DATASET PREDICTIONS --splits FILE --split test` ([Command-line
reference](cli.md#evaluate): the columns, the checks and the report).

```python
from gridfm_datakit_distr.evaluation import evaluate_predictions

result = evaluate_predictions(root, Path("predictions.parquet"), "opf", splits=path, split="test")
print(json.dumps(result.to_dict(), indent=1))
```

**Memory.** `evaluate_predictions` reads the rows of 256 scenarios at a time. The error arrays of a
scenario leave memory as soon as they are pooled. The ids and metadata of the scenarios and files
stay in memory, with a few numbers per scenario for `opf`. The peak therefore depends mostly on the
number of nodes. On a feeder of 3,628 nodes (`csiro_enwl/n01_f1`) it was about 430 MiB for 1,024,
4,096 and 16,384 scenarios, and about 500 MiB for their `test` split alone. If you run the loop
yourself, pass `aggregate_pf` a generator instead of a list to release the arrays in the same way.

**Temporary files.** The 99th percentile is exact, so every power-flow error is needed until the
end. Each of the ten error summaries keeps up to 1 MiB in memory and moves to a temporary file when
it needs more. An error takes 8 bytes on disk. On the feeder above this is 88 kB per scenario, or
1.3 GiB for 16,384 scenarios and about 82 GiB for a million. The files are deleted at the end of the
evaluation, even when it fails.

They go to the system's temporary folder, usually `/tmp`. If it is too small, set the environment
variable `TMPDIR` to an existing folder on a disk with enough free space. Do the same if `/tmp` is a
tmpfs, because its files are held in RAM and the errors would fill the memory after all.

```bash
TMPDIR=/path/on/a/large/disk gridfm_datakit_distr evaluate DATASET PREDICTIONS
```

**Order of the rows.** The order of the prediction rows does not change the metrics, but it can
change the time a lot. Sort them by `scenario_id` when you can. A batch can then skip the row groups
that lie outside its range of ids, if the Parquet files store the statistics of that column. A split
with few, scattered scenarios has wider ranges and reads more row groups than it needs. With rows in
random order every batch reads all the files, and the time grows with the square of the number of
scenarios. The peak for 16,384 scenarios of the feeder above was then about 610 MiB.

**Rounding.** Counts, percentiles and maxima do not depend on how the errors are read. The sums
behind `mae` and `rmse` are taken over blocks of 131,072 errors. With more errors than that, the two
means can differ in the last digits from a sum over the whole array. The difference is rounding
alone, and was below 1e-15 in relative terms on the feeder above.
