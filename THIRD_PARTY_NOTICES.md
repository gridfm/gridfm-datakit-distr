# Third-party code

Code adapted from other projects, with its origin, licence and changes. Each adapted file says so
in its docstring.

| File | Origin | Licence | Changes |
|---|---|---|---|
| `gridfm_datakit_distr/config/value_spec.py` | [gridfm-datakit](https://github.com/gridfm/gridfm-datakit) `gridfm_datakit/utils/value_spec.py`, commit 1b974c0 | Apache License 2.0 | typed for `mypy --strict`; path-less parser `parse_spec`; `to_config` |
| `tests/test_value_spec.py` | gridfm-datakit `tests/test_value_spec.py`, commit 1b974c0 | Apache License 2.0 | imports and paths adapted; tests of the additions |
| `gridfm_datakit_distr/io/datakit_columns.py` | gridfm-datakit `gridfm_datakit/utils/column_names.py` (column lists, verbatim), `gridfm_datakit/save.py` (`INT_COLUMNS`, the `scenario` and `scenario_partition` columns) and `gridfm_datakit/utils/utils.py` (`n_scenario_per_partition`), commit 1b974c0 | Apache License 2.0 | lists unchanged; constants named; `FILES` added |

The Apache License 2.0 text is in `LICENSE`. If the project's own licence changes, a copy of the
Apache License 2.0 stays with these files.

# External data fetched at runtime

Nothing of these is shipped in the package: `fetch` downloads them, with checksums, into a local
cache, and a generated dataset records what it used.

- **Catalog network models**: each source's licence and citation are in
  `gridfm_datakit_distr/networks/catalog.yaml` (with its `license_tier` and SPDX ids), in
  [docs/manual/networks.md](docs/manual/networks.md) and in the network table of every dataset
  (`catalog/networks.parquet`):

  | Source | Data | Licence | Tier |
  |---|---|---|---|
  | `epri_ieee` | IEEE PES test feeders and IEEE European LV test feeder, OpenDSS models from the EPRI OpenDSS distribution (DSS-Extensions mirror) | feeder data: no formal licence; OpenDSS scripts: BSD-3-Clause (Copyright EPRI and DSS-Extensions contributors) | `unspecified` |
  | `epri_circuits` | EPRI distribution test circuits Ckt5, Ckt7, Ckt24 and DPV feeder M1, same distribution | BSD-3-Clause (Copyright EPRI and DSS-Extensions contributors) | `permissive` |
  | `csiro_enwl` | Four-wire LV power network dataset (ENWL feeders), CSIRO, DOI 10.25919/jaae-vc35 | CC-BY-4.0; cable impedance data adapted from Urquhart & Thomson (2019) CC-BY-NC-3.0 | `non_commercial` |
  | `edp` | Non-synthetic European LV rural, LV urban and MV/LV industrial networks, Mendeley Data, DOI 10.17632/gspyzvvrhm.2 | CC-BY-4.0 | `permissive` |
  | `smartds` | NREL SMART-DS v1.0 regional slice (AUS, GSO, SFO `base_peak` feeders), OpenEI OEDI | CC-BY-3.0 | `permissive` |

  A dataset generated from them is a derived work of the networks it includes: its card
  (`README.md`) and `croissant.json` state the most restrictive tier present. Only a dataset of
  `permissive` networks may be redistributed for commercial use.
