# Factor-graph view

How to read a dataset as per-unit arrays for a machine-learning model, and how to send a
model's predictions back to the [evaluation](evaluation.md):
`gridfm_datakit_distr.views.factor_graph`. The view reads the stored tables alone, through
`DatasetReader`, and imports none of OpenDSS, CasADi and PyTorch: the PyTorch Geometric form
(`views/torch_graph.py`) imports PyTorch only when a conversion runs. Nothing is written to the
dataset, and the schema is unchanged.

## 1. The graph

A scenario is a graph of three node types and seven edge types.

| Node type | One per | From |
|---|---|---|
| `conductor` | node `0..N-1` of the variant: a conductor (`a`, `b`, `c`, `n`, `s1`, `s2`) of a bus | `variants/nodes` |
| `pd_element` | enabled power-delivery element at the scenario's network state: line, switch, transformer, capacitor, reactor | `variants/elements`, `states/yprim_state` or `variants/yprim` |
| `device` | enabled load, generator, PV system or storage unit (the units of `VariantData.branches`), then the voltage source, last | `variants/elements`, `scenarios/loads`, `scenarios/der` |

| Edge type | One per | Attributes |
|---|---|---|
| `(conductor, pd_terminal, pd_element)` | terminal position of an element on a node | `terminal`, `position`, `y_self_re`, `y_self_im` |
| `(conductor, device_terminal, device)` | node of a device's terminal | `position`, `is_reference` |
| `(conductor, branch_p, device)` | branch of a device: its first node | none |
| `(conductor, branch_q, device)` | the same branch: its second node | `is_ground` |
| `(conductor, y_state, conductor)` | nonzero entry of `Y_state`, diagonal included | `g`, `b` |
| `(conductor, y_source, conductor)` | nonzero entry of the source admittance `Y_s` | `g`, `b` |
| `(conductor, bounded_pair, conductor)` | pair with voltage limits ([OPF labels](opf.md#the-problem)): a phase and its neutral or ground; two phases at a bus without neutral in a zone without a ground reference; the two ends of a delta or split-phase device's branch; with `networks.voltage_limits.v_nev_max_v`, a capped neutral and ground (`is_ground` 1, `vmin_pu` 0, `vmax_pu` the cap over the node's base) | `is_ground`, `vmin_pu`, `vmax_pu` |

A device draws its power through its branches (`model.pairs.unit_branches`): `wye_g` (each phase
to ground), `wye_n` (each phase to a neutral node, the `is_reference` node), `delta` (`ab`, `bc`,
`ca`, or the two branches of an open delta, `n_branches = 2`; also when a neutral or ground closes
or joins it, its branches then ending on it) or `p2p` (branches between phases: one pair, the
240 V half of a split-phase service included, or the two of a two-phase wye whose star point is
a phase conductor, `n_branches = 2`). The `branch_p` and `branch_q` edges come in the same order. Ground (`node_idx = -1` in the stored
tables) is never an index: a branch or a pair to ground repeats its first node, with
`is_ground = 1`. A terminal position on ground has no `pd_terminal` edge; its entries stay in the
element's Yprim. Every node index of the graph is therefore in some edge index, and batching
offsets all of them.

The arrays of a `(variant_id, state_id)` (`FactorGraphStatic`) are built once and shared by every
scenario at that network state. Each `FactorGraph` adds its scenario's set-points and labels.

## 2. Per unit

Each node `i` has the line-to-neutral base `V_b,i = kv_base_ln · 1e3` (V) of its bus. A network
has one power base `S_b` (VA): the `s_base_va` argument if given, else the configured
`networks.s_base_va`, else `catalog/networks.s_base_va`. Then

```text
v_i = V_i / V_b,i      s = S / S_b      i_i = I_i V_b,i / S_b      y_ij = Y_ij V_b,i V_b,j / S_b
```

so `i = y v` and `s_i = v_i conj(i_i)` hold in per unit as in SI. The same holds for `Y_state`,
every Yprim and `Y_s`. A Yprim position on ground takes the base of the first position on a node
of its own terminal, so each winding of a transformer keeps its own scale; only a terminal entirely
on ground takes the element's first node's base. Costs follow the powers, `c1_pu = c1 S_b` and
`c2_pu = c2 S_b²`, so the objective keeps its value. A current rating is in per unit of the
current base `S_b / V_b` of the element's first position on a node, and an apparent-power rating
in per unit of `S_b`. Every map is a scaling by a nonzero factor, so the inverse is exact to
float64 round-off (§5).

## 3. Reading a dataset

```python
from pathlib import Path

from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset, kcl_residual

root = Path("data/ieee13_small")
train = FactorGraphDataset(root, split="train")  # make_splits(root, task="pf"): in_distribution
# the table of `splits --regime held_out_variants --out` (Evaluation): 1 variant of 8 in test
test = FactorGraphDataset(root, splits=root / "splits" / "held_out_variants.parquet", split="test")
g = train[0]
print(g.static.n_nodes, g.v_pf_pu.shape)  # N, (N, 2)
for batch in train.batches(64):  # one read of each table's parts per batch
    ...
```

Scenarios are selected by the first argument given:

1. `scenario_ids`, which excludes `split` and `splits` (`ValueError` if given together);
2. the rows of `splits` (a table of `evaluation.SPLIT_SCHEMA` or the path of one), restricted to
   `split` if given;
3. `split` alone: that split of `make_splits(root, task=task)`, the `in_distribution` regime;
4. otherwise, every scenario with a label of `task`.

`task="pf"` needs a converged power flow. `task="opf"` needs an OPF label (`opf_status`
`Solve_Succeeded` or `fixed_feasible`, and `verified`: [OPF labels](opf.md)), and the graphs then
carry `FactorGraph.opf`, at the OPF's network state (`opf_meta.opf_state_id`). A class-C label
([OPF labels](opf.md#class-c)) has no power-flow voltages: its `v_pf_pu` is None. A selected
scenario without a label of the task is a `ValueError`, as is a split table with a row that names no
scenario of the dataset, such as one saved before a merge that renumbered its networks
([Evaluation](evaluation.md#splits)). `require_controls_hold=True` (`task="opf"` only) then leaves
out the selected scenarios whose `opf_meta.controls_hold` is False, the labels whose regulators or
switched capacitors would move at the label's dispatch; the scenarios of networks without controls
(null) and those whose controls hold stay. Every OPF label is the optimum at the scenario's taps and
steps, which the graphs hold, so this is a choice of which labels to learn, not a correction.
`load(ids)` reads any scenarios of the dataset at once, selected or not, and with `task="pf"` names
the `pf_status` of one without a converged power flow in its `ValueError`. Scenarios are held in
`scenario_id` order. The arrays of the `cache_size` (default 64) most recent network states are
kept.

## 4. Features and labels

`node_features(g)` gives one float64 matrix per node type, its columns named in
`CONDUCTOR_FEATURES`, `PD_ELEMENT_FEATURES` and `DEVICE_FEATURES`. `edges(g)` gives
`(edge_index, edge_attr)` per edge type, its columns named in `EDGE_FEATURES`.

| Node type | Features |
|---|---|
| `conductor` | conductor class (one-hot), `kv_base_ln`, `nominal_ratio` (`kv_nominal_ln / kv_base_ln`), `is_source`, `is_grounded`, `ground_by_convention`, `vmin_pu`, `vmax_pu` (0 off `v_limit_mask`: on a neutral, and on a phase node bounded phase to phase instead), the scenario's ideal source voltage `e_s` and the diagonal of `Y_s` (0 off the source) |
| `pd_element` | class (one-hot), `n_terminals`, `n_conductors`, `is_tap_dependent`, `rating_a_pu` and `rating_va_pu` with their masks `has_rating_a`, `has_rating_va` |
| `device` | kind (`load`, `pv`, `wind`, `bess`, `dg`, `generator`, `pvsystem`, `storage`, `vsource`; nine, one-hot), connection (one-hot), `n_branches`, `p0_pu`, `q0_pu`, the ZIP weights `z_p, i_p, p_p, z_q, i_q, p_q` (`0, 0, 1, 0, 0, 1` for constant power), `v_rated_pu` |

A device's kind `pv`, `wind`, `bess` or `dg` marks a unit the variant placed, as its
`variants/variants.perturbation` records it. A generator of the network's own files is `generator`,
whatever its name; an OpenDSS `PVSystem` or `Storage` of its own files is `pvsystem` or `storage`
(a dataset before schema 2.4.0 has none: it stored no output of theirs). `DEVICE_FEATURES` has 24
columns: the nine kinds, the five connections and the ten values.

Voltage limits apply to a phase node's voltage to its neutral, or to ground at a bus without
neutral. In a zone without a ground reference (fed through a delta or ungrounded winding: bus 610
of IEEE 123, whose voltage to ground is a convention, `ground_by_convention`; IEEE 37's feeder
behind its delta-delta substation, whose voltage to ground only line capacitance holds) a bus
without neutral is bounded phase to phase instead, so `vmin_pu = vmax_pu = 0` there and
`v_limit_mask` is off; the limits are on its phase-to-phase `bounded_pair` edges. The node limits
are the variant's, read at its first network state: taps and capacitor steps leave the zones as
they are, unless a switched grounded capacitor is all that ties one to ground (in no catalog
network); the `bounded_pair` edges are each state's.

`p0_pu`, `q0_pu` are the powers a device draws at its set-point, as `ScenarioData.s_drawn`: a
load's positive, a generator's, PV system's or storage unit's negative (a charging storage unit's
positive), the source's 0. A ZIP load's are at its rated voltage
`v_rated_pu`. The full Yprim of each element is in `PDElements.yprim_row`, `yprim_col`,
`yprim_pu`, indexed by global terminal position (`PDElements.position_*`).

Labels:

| Field | Shape | Content |
|---|---|---|
| `g.v_pf_pu` | `(N, 2)` or None | the power flow's node voltages (re, im), None without a converged power flow (a class-C OPF label); `static.conductors.v_label_mask` marks the nodes to score (all but the ground-by-convention zone's) |
| `g.opf.v_pu` | `(N, 2)` | the OPF's node voltages |
| `g.opf.p_pu`, `g.opf.q_pu` | `(U,)` | the dispatch, injected (generation positive), of the controls `g.opf.unit_device`: PV, wind, storage, DG, in the stored order of `opf/opf_der` (a storage unit's `p` its set-point) |
| `g.opf.p_avail_pu`, `s_rated_pu`, `q_max_pu`, `c1_pu`, `c2_pu` | `(U,)` | each control's bounds and costs (a generator's circle: `s_rated_pu · p_avail_pu / P^max`) |
| `g.opf.cq_pu` | `(U,)` or None | the reactive tie-break, `q_tiebreak_pu / s_rated` scaled by `S_b²` (None without one) |
| `g.opf.objective`, `source_p_pu`, `source_c1_pu`, `source_c2_pu`, `source_c1_export_pu`, `source_c2_export_pu` | scalar | the label's objective and the source's power and costs, of import and of export ([OPF labels](opf.md#export-price)) |
| `g.opf.controls_hold` | bool or None | `opf_meta.controls_hold`: whether the controls would keep the scenario's taps and steps at the label's dispatch; None without controls |
| `g.opf.zip_objective`, `source_power_at` | str | the label's `opf.zip_objective` and `opf.source_power_at` ([OPF labels](opf.md#the-problem)) |

`opf_objective(g, v_pu, p_pu, q_pu)` gives the OPF's objective from per-unit values alone:
`Σ c2 p² + c1 p` over the source (`source_power_pu(g, v_pu)`, at its terminal or its ideal
voltages as `g.opf.source_power_at`; its export at the export costs) and the controls, plus `Σ cq q²`, minus with `loss_aware` the
source's `c1` times `zip_deviation_pu(g, v_pu)`, how much more the loads draw at `v_pu` than at
their set-points. At the label it is `g.opf.objective` up to the stored float32 set-points and
source voltage (below).

The OPF's dispatch is injected and the device set-points are drawn: `g.opf_device_power()` gives
the drawn `(p, q)` per device at the label, the controls at `-p_pu`, `-q_pu`; a network's own
units (`generator`, `pvsystem`, `storage`) are no controls and stay at `p0_pu`, `q0_pu`, the output
the OPF held them at.

## 5. Kirchhoff's law and the way back

`kcl_residual(g, v_pu, p_pu, q_pu)` evaluates the current balance on the per-unit graph alone, at
every node (source nodes included), with `p_pu`, `q_pu` drawn per device:

```text
r = Y_state v + Y_s (v - e_s) + Σ_branches (i at its first node, -i at its second),
i = conj(s(|v_p - v_q|) / (v_p - v_q)),
```

where `s` is a branch's share of its device's power (its ZIP power at `|v_p - v_q| / v_rated_pu`).
`KCLResidual.backward()` is the largest `|r_i| / gross_i`, where `gross_i` is the sum of the
magnitudes of the currents that cancel at node `i`. Nodes whose gross current is below 1e-9 of the
largest are left out, because a relative error there is round-off. The check raises `ValueError`
for a non-finite residual or gross current at any node, including those below the cutoff.
The stored labels satisfy it to the precision of the stored set-points, with a backward error
at most 2.5e-8 on IEEE 13, a CSIRO
feeder, IEEE 123 and IEEE 8500. None of the catalog networks has generators, PV systems or storage
units of its own; a custom network's own (kinds `generator`, `pvsystem`, `storage`) are read at
their rows in `scenarios/der`, so they enter the check like the variant's units (2.2e-8 on a
four-wire feeder with PV systems and storage units of every connection, the same as without them:
its stiff source's float32 voltage sets it). The residual can serve as a physics loss, or as a check of a
prediction before it is scored.

```python
from gridfm_datakit_distr.evaluation.factor_graph import evaluate_opf, evaluate_pf

r = kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu)
assert r.backward() < 1e-6

e = evaluate_pf(train, g, v_pred_pu)  # evaluate_pf_scenario at the dataset's limits and state
opf = FactorGraphDataset(root, task="opf", split="test")
h = opf[0]
e = evaluate_opf(opf, h, p_pred_pu, q_pred_pu)  # evaluate_opf_scenario of OPFDispatch in SI
```

`denormalize_v(g, v_pu)` returns the complex SI voltages that `evaluate_pf_scenario` takes.
`denormalize_opf_dispatch(g, p_pu, q_pu)` returns the `OPFDispatch` (W, var) that
`evaluate_opf_scenario` takes. `evaluate_pf(dataset, g, v_pu)` and
`evaluate_opf(dataset, g, p_pu, q_pu)` combine them with the scenario's stored data; all three
live in `gridfm_datakit_distr.evaluation.factor_graph` (the views themselves never import the
evaluation). The labels go back to their stored values to float64 round-off, about 1e-16
relative in voltage and in dispatch.

The source voltage is stored in float32, and a stiff source amplifies its rounding.
`source_power_pu(g, g.opf.v_pu)` and the objective it gives can therefore differ from the label's
by a relative error of order 1e-4. `g.opf.source_p_pu` (`opf_meta.source_p_w`) gives the
objective exactly. For the same reason `evaluate_opf_scenario` of a stored label can show a small
objective gap (7e-5 relative on one IEEE 123 label). It is identical whether the dispatch comes
through this view or from `OPFScenarioSpec.label_dispatch`.

## 6. Bus graph

`views.bus_graph.to_bus_graph(g.static)` projects a network of phases `a`, `b`, `c` and neutral
`n` onto its buses. Examples are the CSIRO and EDP four-wire feeders and IEEE 13, 34, 37 and 123.
Node arrays `(N, ...)` become `(B, 4, ...)` (`gather`, zero in a slot a bus lacks; `scatter` goes
back), and `Y_state` becomes 4 x 4 blocks:

- `y_self_pu` `(B, 4, 4)`: one per bus;
- `y_edge_pu` `(E, 4, 4)`: one per ordered pair of coupled buses (`edge_index`).

Nothing is recomputed, and `Y_state` is the sum of its blocks. Two cases raise `ValueError`:
split-phase conductors (`s1`, `s2`, as on IEEE 8500), and an element joining more than two buses.
`gather` and `scatter` also raise `ValueError` on an array of the wrong leading shape.

## 7. PyTorch Geometric

PyTorch and PyTorch Geometric are not dependencies of the package; install them with
`pip install torch torch-geometric`. Without them, the conversions raise `ImportError` with that
command.

On Python 3.11 CPU, 30 tests passed with `torch==2.10.0` and `torch-geometric==2.8.1`.
On the same setup with `torch==2.16.0`, the import of `torch_geometric` failed because
`torch.jit.script` was missing.

```python
from torch_geometric.loader import DataLoader

from gridfm_datakit_distr.views.torch_graph import TorchFactorGraphDataset, to_hetero_data

data = to_hetero_data(g)  # HeteroData: x per node type, edge_index and edge_attr per edge type
loader = DataLoader(TorchFactorGraphDataset(train), batch_size=32, shuffle=True)
```

`TorchFactorGraphDataset.__getitems__` reads a whole batch with one `FactorGraphDataset.load`.
PyTorch's `DataLoader` and PyG's call it in place of `__getitem__` per item, so a batch costs one
read of each table, not one per scenario.

## 8. QSTS sequences and multi-period planned windows

On a QSTS dataset (`scenarios.mode: qsts`, schema 2.5.0+), each `FactorGraph` carries four
optional temporal fields from `scenarios/scenario_meta` (`trajectory_id`, `step_idx`, `elapsed_s`
and `duration_s`; all `None` for snapshot datasets and earlier schemas). `to_hetero_data` attaches
the same fields as 1-element `torch.long` tensors when `trajectory_id` is present.

Calling `FactorGraphDataset(qsts_root, split="train")` without an explicit split table is refused
(`ValueError`), because the default `in_distribution` hash splits correlated timesteps of one
trajectory across train and test. Pass a temporal split table from
`gridfm_datakit_distr.evaluation.make_temporal_splits` (or `splits --regime temporal --out ...`):

```python
from gridfm_datakit_distr.evaluation import make_temporal_splits
from gridfm_datakit_distr.views.window_graph import SequenceGraphDataset, WindowGraphDataset

splits, report = make_temporal_splits(root, "temporal")

# Fixed-length consecutive labelled windows within one trajectory and one split
train_seq = SequenceGraphDataset(root, length=4, stride=1, task="pf", splits=splits, split="train")
window_graphs = train_seq[0]  # tuple of 4 FactorGraph instances in step order

# Multi-period planned windows from plans/* aligned with their H FactorGraphs
train_plans = WindowGraphDataset(root, splits=splits, split="train")  # verified plans
w = train_plans[0]  # w.graphs (H), w.p_pu (H, U), w.q_pu (H, U), w.e_planned_j (H+1, B)
```

- `SequenceGraphDataset` wraps `io.sequences.dataset_windows` and `FactorGraphDataset`: every
  window stays inside one trajectory, never crosses a missing/unlabelled step, and stays inside
  the requested split.
- `WindowGraphDataset` reads `plans/*` (`io.windows.read_windows`), keeps complete verified plans
  by default (`only_verified=True`), checks that every period's `state_id` matches the stored
  scenario, and keeps only windows whose `H` periods all belong to the selected split.
  `views.window_graph.to_hetero_window(w)` converts a `PlannedWindowGraph` into `H` PyTorch
  Geometric `HeteroData` objects with `device.plan_mask`, `p_plan_pu`, `q_plan_pu`,
  `storage_plan_mask`, `e_before_j` and `e_after_j`.

`HeteroData` carries the labels of §4:

- `conductor`: `y` (`v_pf_pu`, NaN when it is None), `v_label_mask`, `base_v`, and `y_opf` with
  OPF targets;
- `device`, with OPF targets: `opf_mask` and the dispatch, bounds and costs, scattered per device,
  0 off the controls;
- the graph: `scenario_id`, `s_base_va`, `has_pf_label`, and with OPF targets `objective`,
  `source_p_pu`, `source_c1_pu`, `source_c2_pu`, `source_c1_export_pu`, `source_c2_export_pu`.

A prediction per device `(D,)` of one graph, gathered at `g.opf.unit_device`, goes back through
`denormalize_opf_dispatch` (`gridfm_datakit_distr.evaluation.factor_graph`).
