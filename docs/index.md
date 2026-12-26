# gridfm-datakit-distr

**gridfm-datakit-distr** generates machine-learning datasets of power flows in **three-phase
unbalanced distribution networks**: MV and LV, including European four-wire LV feeders with an
explicit neutral. It is the distribution counterpart of
[gridfm-datakit](https://github.com/gridfm/gridfm-datakit).

- **The truth, per conductor.** OpenDSS solves the full three-phase model. Every node (phases and
  neutral) gets its voltage, and the primitive admittance of every element is stored (the network
  admittance is assembled from them), so currents, flows and injections follow exactly.
- **Real networks.** A catalog of IEEE test feeders, 128 four-wire ENWL feeders (CSIRO) and EDP
  MV/LV networks, downloaded with checksums and checked by a conformance suite, plus local OpenDSS
  circuits (`networks.custom`).
- **Variety.** Variants (line lengths, neutral impedances, earthing, source impedance, phases of
  customers, switching topology, rooftop PV, wind, storage, dispatchable generators) and scenarios
  (constant-power or ZIP load profiles, PV and wind output, optional volt-var and volt-watt
  inverter controls, source voltage, regulator and capacitor states).
- **Physics-checked labels.** A scenario counts as converged only if every load and generator
  delivers its setpoint; a sample of scenarios gets its Kirchhoff residual recorded. Failures are
  recorded, never dropped.
- **OPF labels (optional).** The minimum-cost unbalanced AC OPF of every scenario, with the PV and
  wind units, dispatchable generators and the storage units' reactive power as controls, solved
  with Ipopt and verified in OpenDSS.
- **Reproducible.** On one machine the same config, seed and library versions give the same
  tables, whatever the number of processes; only the measured wall times differ.
- **State estimation.** Meters placed on the stored power flows, their noisy readings simulated
  on demand, reference estimators and a scorer centred on the customers no meter reads
  (`dsse-export`, `dsse-evaluate`).
- **gridfm-graphkit.** `export-posseq` writes the positive-sequence equivalent of a dataset in
  gridfm-datakit's format.

Start with [Installation](installation.md) and [Getting started](manual/getting_started.md). The
manual explains [networks](manual/networks.md), [variants](manual/variants.md),
[scenarios](manual/scenarios.md), [OPF labels](manual/opf.md),
[evaluation](manual/evaluation.md), the [factor-graph view](manual/factor_graph.md) for
machine learning and [state estimation](manual/state_estimation.md); the references list every
[output table](manual/outputs.md), [config key](manual/config.md) and
[command](manual/cli.md).
